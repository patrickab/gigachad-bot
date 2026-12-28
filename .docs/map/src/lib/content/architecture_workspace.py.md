# `src/lib/content/architecture_workspace.py`

Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk.

A workspace is every LikeC4 source file (`.c4`) below one location plus the saved diagram positions. A project linked to a checked-out repository keeps its architecture there, others keep it in the database; this module hides the difference. Parsing, layout and edits happen in the C4 service.

Consumes:
- The byte store contract of `lib.storage.data_store`, met by the database store and by the directory storage defined here
- `linked_root` in the project's `project.json` and the rule of `lib.host_files.project_folder`, applied to the workspace roots that have `docs/architecture`
- `git ls-files` for which files of a linked repository count

Provides:
- A snapshot of all sources and layouts with the revisions a commit must still match
- The absolute folder of a workspace on disk, none for one in the database
- The error types for a refused architecture request and for a project without architecture

Invariants:
- A key never leaves the workspace directory, symlinks resolved
- Only `.c4` sources and `.likec4/*.likec4.snap` layouts are written
- Snapshot texts are keyed by workspace-relative path, revisions by storage key
- A commit gets every layout to keep: a stored one missing from them is deleted

Facts:
- On disk every revision is checked before the first write, but the writes are not one transaction
- The directory storage takes `ABSENT` as the revision of a missing file, as the database store does
- The linked repository is used only while it is a workspace root and has a `docs/architecture` directory; otherwise the database holds the workspace
- For an unlinked project the first root named like it that has `docs/architecture` wins, which can differ from the project list's `folder` when two roots share the name
- Changed sources are revision-checked, a source missing from the snapshot must still be absent; new layouts overwrite what appeared meanwhile
- A source the listing leaves out (git-ignored, symlink) but that exists on disk cannot be written by a commit: it raises a storage conflict
- Deletions run after the write, one by one and unchecked; the C4 service leaves a layout out of its answer only when its view is gone from a model without errors
- A leftover layout is still read but has no effect as long as no view has its name
- Tracked files deleted from disk are still listed by git and are filtered out

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/host_files/project_folder.py`](../host_files/project_folder.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../../backend/routes/architecture.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/architecture_service.py`](architecture_service.py.md)
- [`src/lib/content/c4_service.py`](c4_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureError`](#interface-ArchitectureError) | class | ×5 | ×5 | A request the workspace cannot honour. | `src/lib/content/architecture_workspace.py:45-46` |
| [`ArchitectureStore`](#interface-ArchitectureStore) | class | ×5 | ×12 | The architecture workspace at one location of *files*. | `src/lib/content/architecture_workspace.py:154-241` |
| [`ArchitectureNotFound`](#interface-ArchitectureNotFound) | class | ×3 | ×3 | The project has no architecture workspace yet. | `src/lib/content/architecture_workspace.py:49-50` |
| [`Snapshot`](#interface-Snapshot) | class | ×2 | ×2 | Workspace contents plus the revisions a commit must still match. | `src/lib/content/architecture_workspace.py:61-69` |
| [`split_source_path`](#interface-split_source_path) | function | ×1 | ×1 | The project and workspace-relative path in `graph/&lt;slug>/&lt;relative>.c4`, None for any other path. | `src/lib/content/architecture_workspace.py:53-57` |
| [`DirectoryFiles`](#interface-DirectoryFiles) | class | ×0 | ×0 | A directory on disk as workspace storage, e.g. a checked-out repository. | `src/lib/content/architecture_workspace.py:72-151` |
| [`SNAPSHOT_DIR`](#interface-SNAPSHOT_DIR) | constant | ×0 | ×0 |  | `src/lib/content/architecture_workspace.py:41` |
| [`SNAPSHOT_SUFFIX`](#interface-SNAPSHOT_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/content/architecture_workspace.py:42` |
| [`SOURCE_SUFFIX`](#interface-SOURCE_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/content/architecture_workspace.py:37` |
| [`WORKSPACE_ARCHITECTURE_DIR`](#interface-WORKSPACE_ARCHITECTURE_DIR) | constant | ×0 | ×0 |  | `src/lib/content/architecture_workspace.py:39` |

<a id="interface-ArchitectureError"></a>

**`ArchitectureError`** · `src/lib/content/architecture_workspace.py:45-46` · class · ×5 files · ×5 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

<a id="interface-ArchitectureStore"></a>

**`ArchitectureStore`** · `src/lib/content/architecture_workspace.py:154-241` · class · ×5 files · ×12 uses

```python
class ArchitectureStore
```

The architecture workspace at one location of *files*.

<a id="interface-ArchitectureNotFound"></a>

**`ArchitectureNotFound`** · `src/lib/content/architecture_workspace.py:49-50` · class · ×3 files · ×3 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

<a id="interface-Snapshot"></a>

**`Snapshot`** · `src/lib/content/architecture_workspace.py:61-69` · class · ×2 files · ×2 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

<a id="interface-split_source_path"></a>

**`split_source_path`** · `src/lib/content/architecture_workspace.py:53-57` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

The project and workspace-relative path in `graph/<slug>/<relative>.c4`, None for any other path.

<a id="interface-DirectoryFiles"></a>

**`DirectoryFiles`** · `src/lib/content/architecture_workspace.py:72-151` · class · ×0 files · ×0 uses

```python
class DirectoryFiles
```

A directory on disk as workspace storage, e.g. a checked-out repository.

- A stale write is refused before anything is written. One that fails midway leaves the files written so far
- Listing skips symlinks and, in a git work tree, what git ignores

<a id="interface-SNAPSHOT_DIR"></a>

**`SNAPSHOT_DIR`** · `src/lib/content/architecture_workspace.py:41` · constant · ×0 files · ×0 uses

```python
SNAPSHOT_DIR
```

<a id="interface-SNAPSHOT_SUFFIX"></a>

**`SNAPSHOT_SUFFIX`** · `src/lib/content/architecture_workspace.py:42` · constant · ×0 files · ×0 uses

```python
SNAPSHOT_SUFFIX
```

<a id="interface-SOURCE_SUFFIX"></a>

**`SOURCE_SUFFIX`** · `src/lib/content/architecture_workspace.py:37` · constant · ×0 files · ×0 uses

```python
SOURCE_SUFFIX
```

<a id="interface-WORKSPACE_ARCHITECTURE_DIR"></a>

**`WORKSPACE_ARCHITECTURE_DIR`** · `src/lib/content/architecture_workspace.py:39` · constant · ×0 files · ×0 uses

```python
WORKSPACE_ARCHITECTURE_DIR
```
