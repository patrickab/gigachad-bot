# `src/lib/content/workbench.py`

Defines where workbench documents lie on disk and which file endings the workbench edits.

Consumes:
- The workbench root folder

Provides:
- Kind of a file by suffix and the suffix of a new document per kind
- Folder of a document, and the moves of a project's folders on rename

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/foundation/naming.py`](../foundation/naming.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/document_service.py`](document_service.py.md)
- [`src/lib/content/project_rename.py`](project_rename.py.md)
- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/content/workbench_links.py`](workbench_links.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnsupportedPath`](#interface-UnsupportedPath) | class | ×2 | ×5 | The workbench does not work on what the path names. The message is fit for the user. | `src/lib/content/workbench.py:27-28` |
| [`document_folder`](#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError when either cannot name a folder. | `src/lib/content/workbench.py:48-50` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×2 | The kind of *path* by its suffix, None for a file the workbench does not edit. | `src/lib/content/workbench.py:31-33` |
| [`require_kind`](#interface-require_kind) | function | ×2 | ×2 |  | `src/lib/content/workbench.py:36-40` |
| [`KINDS`](#interface-KINDS) | constant | ×1 | ×1 |  | `src/lib/content/workbench.py:18` |
| [`Kind`](#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:17` |
| [`NEW_DOCUMENT_SUFFIXES`](#interface-NEW_DOCUMENT_SUFFIXES) | constant | ×1 | ×1 |  | `src/lib/content/workbench.py:22` |
| [`kind_directory`](#interface-kind_directory) | function | ×1 | ×3 | The folder of all *kind* documents, also where chats without a folder of their own run. | `src/lib/content/workbench.py:43-45` |
| [`new_folder`](#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside. | `src/lib/content/workbench.py:54-63` |
| [`directory_moves`](#interface-directory_moves) | function | ×0 | ×0 | `(old, new)` paths of every kind when project *old* becomes *new*, whether they exist on disk or not. | `src/lib/content/workbench.py:72-74` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/workbench.py:24` |
| [`move_project_directories`](#interface-move_project_directories) | function | ×0 | ×0 | Move all directories of project *old* to *new*, or none when one fails. Returns the `(old, new)` paths. | `src/lib/content/workbench.py:90-107` |
| [`project_directories`](#interface-project_directories) | function | ×0 | ×0 | The existing directories of project *slug*, at most one per kind. | `src/lib/content/workbench.py:66-69` |
| [`restore_directories`](#interface-restore_directories) | function | ×0 | ×0 | Undo *moves* of `move_project_directories`. One that cannot be undone is only logged. | `src/lib/content/workbench.py:110-116` |

<a id="interface-UnsupportedPath"></a>

**`UnsupportedPath`** · `src/lib/content/workbench.py:27-28` · class · ×2 files · ×5 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names. The message is fit for the user.

<a id="interface-document_folder"></a>

**`document_folder`** · `src/lib/content/workbench.py:48-50` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError when either cannot name a folder.

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/content/workbench.py:31-33` · function · ×2 files · ×2 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The kind of *path* by its suffix, None for a file the workbench does not edit.

<a id="interface-require_kind"></a>

**`require_kind`** · `src/lib/content/workbench.py:36-40` · function · ×2 files · ×2 uses

```python
def require_kind(path: str | Path) -> Kind
```

<a id="interface-KINDS"></a>

**`KINDS`** · `src/lib/content/workbench.py:18` · constant · ×1 files · ×1 uses

```python
KINDS: tuple[Kind, ...]
```

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/content/workbench.py:17` · constant · ×1 files · ×5 uses

```python
Kind
```

<a id="interface-NEW_DOCUMENT_SUFFIXES"></a>

**`NEW_DOCUMENT_SUFFIXES`** · `src/lib/content/workbench.py:22` · constant · ×1 files · ×1 uses

```python
NEW_DOCUMENT_SUFFIXES: dict[Kind, str]
```

<a id="interface-kind_directory"></a>

**`kind_directory`** · `src/lib/content/workbench.py:43-45` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of all *kind* documents, also where chats without a folder of their own run.

<a id="interface-new_folder"></a>

**`new_folder`** · `src/lib/content/workbench.py:54-63` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside.

<a id="interface-directory_moves"></a>

**`directory_moves`** · `src/lib/content/workbench.py:72-74` · function · ×0 files · ×0 uses

```python
def directory_moves(root: Path, old: str, new: str) -> list[tuple[str, str]]
```

`(old, new)` paths of every kind when project *old* becomes *new*, whether they exist on disk or not.

<a id="interface-log"></a>

**`log`** · `src/lib/content/workbench.py:24` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project_directories"></a>

**`move_project_directories`** · `src/lib/content/workbench.py:90-107` · function · ×0 files · ×0 uses

```python
def move_project_directories(root: Path, old: str, new: str) -> list[tuple[Path, Path]]
```

Move all directories of project *old* to *new*, or none when one fails. Returns the `(old, new)` paths.

An existing destination raises FileExistsError, unless it holds only empty directories.

<a id="interface-project_directories"></a>

**`project_directories`** · `src/lib/content/workbench.py:66-69` · function · ×0 files · ×0 uses

```python
def project_directories(root: Path, slug: str) -> list[Path]
```

The existing directories of project *slug*, at most one per kind.

<a id="interface-restore_directories"></a>

**`restore_directories`** · `src/lib/content/workbench.py:110-116` · function · ×0 files · ×0 uses

```python
def restore_directories(moves: list[tuple[Path, Path]]) -> None
```

Undo *moves* of `move_project_directories`. One that cannot be undone is only logged.
