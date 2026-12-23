# `src/lib/architecture_workspace.py`

Storage for LikeC4 architecture workspaces.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../backend/routes/architecture.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/architecture_service.py`](architecture_service.py.md)
- [`src/lib/c4_service.py`](c4_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureError`](#interface-ArchitectureError) | class | ×5 | ×5 | A request the workspace cannot honour. | `src/lib/architecture_workspace.py:48-49` |
| [`ArchitectureStore`](#interface-ArchitectureStore) | class | ×5 | ×10 | Reads and commits the workspace rooted at one location of *files*. | `src/lib/architecture_workspace.py:158-247` |
| [`ArchitectureNotFound`](#interface-ArchitectureNotFound) | class | ×3 | ×3 | The project has no architecture workspace yet. | `src/lib/architecture_workspace.py:52-53` |
| [`Snapshot`](#interface-Snapshot) | class | ×2 | ×2 | Workspace contents plus the revisions a commit must still match. | `src/lib/architecture_workspace.py:64-72` |
| [`split_source_path`](#interface-split_source_path) | function | ×1 | ×1 | ``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None. | `src/lib/architecture_workspace.py:56-60` |
| [`DirectoryFiles`](#interface-DirectoryFiles) | class | ×0 | ×0 | A directory on disk as workspace storage, e.g. a checked-out repository. | `src/lib/architecture_workspace.py:75-155` |
| [`SNAPSHOT_DIR`](#interface-SNAPSHOT_DIR) | constant | ×0 | ×0 |  | `src/lib/architecture_workspace.py:44` |
| [`SNAPSHOT_SUFFIX`](#interface-SNAPSHOT_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/architecture_workspace.py:45` |
| [`SOURCE_SUFFIX`](#interface-SOURCE_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/architecture_workspace.py:40` |
| [`WORKSPACE_ARCHITECTURE_DIR`](#interface-WORKSPACE_ARCHITECTURE_DIR) | constant | ×0 | ×0 |  | `src/lib/architecture_workspace.py:42` |

<a id="interface-ArchitectureError"></a>

**`ArchitectureError`** · `src/lib/architecture_workspace.py:48-49` · class · ×5 files · ×5 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

<a id="interface-ArchitectureStore"></a>

**`ArchitectureStore`** · `src/lib/architecture_workspace.py:158-247` · class · ×5 files · ×10 uses

```python
class ArchitectureStore
```

Reads and commits the workspace rooted at one location of *files*.

<a id="interface-ArchitectureNotFound"></a>

**`ArchitectureNotFound`** · `src/lib/architecture_workspace.py:52-53` · class · ×3 files · ×3 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

<a id="interface-Snapshot"></a>

**`Snapshot`** · `src/lib/architecture_workspace.py:64-72` · class · ×2 files · ×2 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

<a id="interface-split_source_path"></a>

**`split_source_path`** · `src/lib/architecture_workspace.py:56-60` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None.

<a id="interface-DirectoryFiles"></a>

**`DirectoryFiles`** · `src/lib/architecture_workspace.py:75-155` · class · ×0 files · ×0 uses

```python
class DirectoryFiles
```

A directory on disk as workspace storage, e.g. a checked-out repository.

Revisions are content digests. ``apply`` checks every revision before
writing anything, but unlike the database the writes are not one transaction.
Inside a git work tree, listing follows git: ignored files and ``.git`` are
skipped, exactly as ``git status`` sees them. Symlinks are never listed.

<a id="interface-SNAPSHOT_DIR"></a>

**`SNAPSHOT_DIR`** · `src/lib/architecture_workspace.py:44` · constant · ×0 files · ×0 uses

```python
SNAPSHOT_DIR
```

<a id="interface-SNAPSHOT_SUFFIX"></a>

**`SNAPSHOT_SUFFIX`** · `src/lib/architecture_workspace.py:45` · constant · ×0 files · ×0 uses

```python
SNAPSHOT_SUFFIX
```

<a id="interface-SOURCE_SUFFIX"></a>

**`SOURCE_SUFFIX`** · `src/lib/architecture_workspace.py:40` · constant · ×0 files · ×0 uses

```python
SOURCE_SUFFIX
```

<a id="interface-WORKSPACE_ARCHITECTURE_DIR"></a>

**`WORKSPACE_ARCHITECTURE_DIR`** · `src/lib/architecture_workspace.py:42` · constant · ×0 files · ×0 uses

```python
WORKSPACE_ARCHITECTURE_DIR
```
