# `src/lib/content/workbench.py`

Defines where workbench documents lie on disk and which file endings the workbench edits.

Consumes:
- The workbench root folder

Provides:
- Kind of a file by suffix, folder of a document, and the moves of a project's folders on rename

Facts:
- The suffix of a new document is the first one listed for its kind, so the order of the suffix table matters (`.tex` first)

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
| [`UnsupportedPath`](#interface-UnsupportedPath) | class | ×2 | ×5 | The workbench does not work on what the path names, the message says why. | `src/lib/content/workbench.py:31-32` |
| [`document_folder`](#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/content/workbench.py:58-60` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×2 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/content/workbench.py:35-37` |
| [`require_kind`](#interface-require_kind) | function | ×2 | ×2 | `kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit. | `src/lib/content/workbench.py:40-45` |
| [`KINDS`](#interface-KINDS) | constant | ×1 | ×1 |  | `src/lib/content/workbench.py:24` |
| [`Kind`](#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:23` |
| [`kind_directory`](#interface-kind_directory) | function | ×1 | ×3 | The folder of every *kind* document, where their chats run unless they have a project folder of their own. | `src/lib/content/workbench.py:53-55` |
| [`new_folder`](#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/content/workbench.py:64-74` |
| [`suffix_of`](#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/content/workbench.py:48-50` |
| [`directory_moves`](#interface-directory_moves) | function | ×0 | ×0 | `(old, new)` absolute directory paths of every kind when project *old* becomes *new*, existing on disk or not. | `src/lib/content/workbench.py:83-85` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/workbench.py:28` |
| [`move_project_directories`](#interface-move_project_directories) | function | ×0 | ×0 | Move every directory of project *old* to *new*, returning the moves done. | `src/lib/content/workbench.py:101-120` |
| [`project_directories`](#interface-project_directories) | function | ×0 | ×0 | The existing document directories of project *slug*, one per kind at most. | `src/lib/content/workbench.py:77-80` |
| [`restore_directories`](#interface-restore_directories) | function | ×0 | ×0 | Undo *moves* from `move_project_directories`, latest first, logging a move that cannot be undone. | `src/lib/content/workbench.py:123-129` |

<a id="interface-UnsupportedPath"></a>

**`UnsupportedPath`** · `src/lib/content/workbench.py:31-32` · class · ×2 files · ×5 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names, the message says why.

<a id="interface-document_folder"></a>

**`document_folder`** · `src/lib/content/workbench.py:58-60` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/content/workbench.py:35-37` · function · ×2 files · ×2 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

<a id="interface-require_kind"></a>

**`require_kind`** · `src/lib/content/workbench.py:40-45` · function · ×2 files · ×2 uses

```python
def require_kind(path: str | Path) -> Kind
```

`kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit.

<a id="interface-KINDS"></a>

**`KINDS`** · `src/lib/content/workbench.py:24` · constant · ×1 files · ×1 uses

```python
KINDS: tuple[Kind, ...]
```

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/content/workbench.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

<a id="interface-kind_directory"></a>

**`kind_directory`** · `src/lib/content/workbench.py:53-55` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of every *kind* document, where their chats run unless they have a project folder of their own.

<a id="interface-new_folder"></a>

**`new_folder`** · `src/lib/content/workbench.py:64-74` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with
everything inside, a folder that existed before never is.

<a id="interface-suffix_of"></a>

**`suffix_of`** · `src/lib/content/workbench.py:48-50` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

<a id="interface-directory_moves"></a>

**`directory_moves`** · `src/lib/content/workbench.py:83-85` · function · ×0 files · ×0 uses

```python
def directory_moves(root: Path, old: str, new: str) -> list[tuple[str, str]]
```

`(old, new)` absolute directory paths of every kind when project *old* becomes *new*, existing on disk or not.

<a id="interface-log"></a>

**`log`** · `src/lib/content/workbench.py:28` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project_directories"></a>

**`move_project_directories`** · `src/lib/content/workbench.py:101-120` · function · ×0 files · ×0 uses

```python
def move_project_directories(root: Path, old: str, new: str) -> list[tuple[Path, Path]]
```

Move every directory of project *old* to *new*, returning the moves done.

- A destination holding only empty directories (left by a deleted project) is removed first
- Any other existing destination raises FileExistsError
- A failed move puts back the ones already done, then raises

<a id="interface-project_directories"></a>

**`project_directories`** · `src/lib/content/workbench.py:77-80` · function · ×0 files · ×0 uses

```python
def project_directories(root: Path, slug: str) -> list[Path]
```

The existing document directories of project *slug*, one per kind at most.

<a id="interface-restore_directories"></a>

**`restore_directories`** · `src/lib/content/workbench.py:123-129` · function · ×0 files · ×0 uses

```python
def restore_directories(moves: list[tuple[Path, Path]]) -> None
```

Undo *moves* from `move_project_directories`, latest first, logging a move that cannot be undone.
