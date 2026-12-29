# `src/lib/content/architecture_service.py`

Applies changes to a project's architecture diagram sources and saves them, retrying when another edit came first.

A change is an optional rewrite of the source texts followed by editing operations that the local diagram service applies. The backend's architecture routes use it so that edits from several places do not fail on the first write conflict.

Consumes:
- The architecture workspace store: reads a snapshot and commits it, raising `StorageConflictError` when the workspace changed meanwhile
- The diagram service client (`c4_service`), which applies the operations and reports parse errors

Provides:
- A change is read, applied and committed anew up to 3 times on a storage conflict; the third conflict is raised
- An empty workspace is refused unless the caller passes a project check and it passes
- A `strict` change is refused on any parse error, with a message naming the file, the line and, for a dangling reference, what still uses a deleted file
- A `prune` change first removes what still names an element the source rewrite removed

Invariants:
- A change's `edit` function must be safe to run again, since each retry runs it on a fresh snapshot

Facts:
- New layouts and deletions are saved without a conflict check, per `apply`'s docstring: two devices changing them at once overwrite each other
- The dangling-reference message depends on the wording of LikeC4's `Could not resolve reference to ... named 'x'` error
- With `prune`, error lines are mapped from the pruned text back to the typed text before they are reported

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/content/c4_service.py`](c4_service.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../../backend/routes/architecture.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Change`](#interface-Change) | class | ×1 | ×5 | What to change in the sources: first *edit* rewrites their texts, then *ops* apply. | `src/lib/content/architecture_service.py:20-30` |
| [`require_project`](#interface-require_project) | function | ×1 | ×3 |  | `src/lib/content/architecture_service.py:33-37` |
| [`apply`](#interface-apply) | function | ×0 | ×0 | Apply *change* and save the outcome. | `src/lib/content/architecture_service.py:62-92` |

<a id="interface-Change"></a>

**`Change`** · `src/lib/content/architecture_service.py:20-30` · class · ×1 files · ×5 uses

```python
class Change
```

What to change in the sources: first *edit* rewrites their texts, then *ops* apply.

<a id="interface-require_project"></a>

**`require_project`** · `src/lib/content/architecture_service.py:33-37` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

<a id="interface-apply"></a>

**`apply`** · `src/lib/content/architecture_service.py:62-92` · function · ×0 files · ×0 uses

```python
async def apply(store: ArchitectureStore, change: Change, *, check_project: Callable[[], None] | None = None) -> ApplyResult
```

Apply *change* and save the outcome.

- An empty workspace is refused, unless *check_project* is given and passes
- New layouts and deletions are saved unchecked, so two devices changing them at once overwrite each other
