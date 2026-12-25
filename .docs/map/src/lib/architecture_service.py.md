# `src/lib/architecture_service.py`

Applies edits to a project's architecture diagram, checks them and saves them, retrying when another edit came first.

Diagram edits, hand edits of the source and file deletions made through the architecture routes all go through here, so none of them is saved when the diagram service refused it; a linked repository's files can also be saved as plain files, without this check. It reads the project's architecture files, lets the C4 service (the LikeC4 parser and layouter) apply the change, and commits the result.

Consumes:
- The C4 service for the edited sources, layouts and parse errors
- An architecture workspace that raises `StorageConflictError` when a changed file moved on or a new source appeared
- LikeC4's wording of dangling-reference errors, matched by a regular expression to phrase refusals

Provides:
- Validated writes: operations are validated again on freshly read files before each retry
- Refusals of a strict change that name the file and line of the first parse error, and the name still referred to when it is a dangling reference
- For a change that asks for pruning, the uses of elements it removed go with them: the C4 service gets the sources from before the edit

Invariants:
- Store reads, edits, project checks and commits can block, so they run off the event loop
- A strict change is refused on any parse error, any other only on errors it introduces

Facts:
- A change's edit runs again on each retry, so what it compares against is the freshly read source; what it raises reaches the caller
- Pruning can move lines, so a refusal maps the error's line back to the text the edit produced
- New layouts, deletions, and files read but not changed are not revision-checked: two devices racing on those can overwrite each other, accepted because one user edits one workspace
- After three lost races the storage conflict reaches the caller
- A change to a workspace that has no sources yet is accepted only when the caller passes a project check; deleting the last source needs none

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
| [`Change`](#interface-Change) | class | ×1 | ×4 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/architecture_service.py:27-40` |
| [`require_project`](#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/architecture_service.py:43-48` |
| [`apply`](#interface-apply) | function | ×0 | ×0 | Apply *change* and commit the outcome. | `src/lib/architecture_service.py:74-106` |

<a id="interface-Change"></a>

**`Change`** · `src/lib/architecture_service.py:27-40` · class · ×1 files · ×4 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce. With *prune*, connections, view entries, views and
``extend`` blocks naming an element that ``edit`` removed go with it.

<a id="interface-require_project"></a>

**`require_project`** · `src/lib/architecture_service.py:43-48` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

<a id="interface-apply"></a>

**`apply`** · `src/lib/architecture_service.py:74-106` · function · ×0 files · ×0 uses

```python
async def apply(store: ArchitectureStore, change: Change, *, check_project: Callable[[], None] | None = None) -> ApplyResult
```

Apply *change* and commit the outcome.

With *check_project*, an empty workspace is accepted once that check passes.
