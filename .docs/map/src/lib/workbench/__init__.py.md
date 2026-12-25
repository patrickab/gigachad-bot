# `src/lib/workbench/__init__.py`

Decides where workbench documents (LaTeX, Markdown) live on disk and moves them with their project.

The workbench is where a user edits a document beside a chat with an agent. Markdown, PDF and canvas chats run in one folder per kind, LaTeX chats in the folder of their LaTeX project, and every document stored here has a folder of its own inside its project's folder. Renaming a project has to move its folders of all kinds together, which happens here.

Consumes:
- The workbench root folder, handed in by the caller

Provides:
- The kind of a file by its suffix and the suffix of a new document
- The path `<root>/<kind>/<slug>/<stem>/` for a document, refusing empty, nested or hidden names
- A project's folders moved to a new name for all kinds, or none of them when moving one fails, unless putting a moved one back fails too

Invariants:
- `.tex` stays the first LaTeX suffix: a new document takes the first suffix of its kind
- A failed project move tries to put back the folders already moved before it raises; one that cannot be put back is only logged

Facts:
- The suffix table here holds none for canvases, so asking for the suffix of a canvas raises `StopIteration`
- PDFs and canvases stay where they are, a canvas in the app's storage or on disk: their kind folders only serve as working directories for chats
- A destination folder left by a deleted project is removed only when it holds nothing but empty folders; anything else raises `FileExistsError`
- The context manager for a new folder removes the topmost folder it created when its block fails, never one that existed before
- Notebooks are a workbench chat kind but no document kind here

## Directory

- [`src/lib/workbench/`](../workbench.md)

## Imports

- [`src/lib/naming.py`](../naming.py.md)

## Imported by

- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/document_service.py`](../document_service.py.md)
- [`src/lib/project_rename.py`](../project_rename.py.md)
- [`src/lib/references.py`](../references.py.md)
- [`src/lib/workbench/links.py`](links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`kind_of`](#interface-kind_of) | function | ×3 | ×3 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/workbench/__init__.py:31-33` |
| [`KINDS`](#interface-KINDS) | constant | ×1 | ×1 |  | `src/lib/workbench/__init__.py:24` |
| [`Kind`](#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/workbench/__init__.py:23` |
| [`document_folder`](#interface-document_folder) | function | ×1 | ×3 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/workbench/__init__.py:46-48` |
| [`kind_directory`](#interface-kind_directory) | function | ×1 | ×3 | The folder of every *kind* document, where their chats run unless they have a project folder of their own. | `src/lib/workbench/__init__.py:41-43` |
| [`new_folder`](#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/workbench/__init__.py:52-61` |
| [`suffix_of`](#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/workbench/__init__.py:36-38` |
| [`directory_moves`](#interface-directory_moves) | function | ×0 | ×0 | `(old, new)` absolute directory paths of every kind when project *old* becomes *new*, existing on disk or not. | `src/lib/workbench/__init__.py:70-72` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workbench/__init__.py:28` |
| [`move_project_directories`](#interface-move_project_directories) | function | ×0 | ×0 | Move every directory of project *old* to *new*, returning the moves done. | `src/lib/workbench/__init__.py:88-107` |
| [`project_directories`](#interface-project_directories) | function | ×0 | ×0 | The existing document directories of project *slug*, one per kind at most. | `src/lib/workbench/__init__.py:64-67` |
| [`restore_directories`](#interface-restore_directories) | function | ×0 | ×0 | Undo *moves* from `move_project_directories`, latest first, logging a move that cannot be undone. | `src/lib/workbench/__init__.py:110-116` |

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/workbench/__init__.py:31-33` · function · ×3 files · ×3 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

<a id="interface-KINDS"></a>

**`KINDS`** · `src/lib/workbench/__init__.py:24` · constant · ×1 files · ×1 uses

```python
KINDS: tuple[Kind, ...]
```

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/workbench/__init__.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

<a id="interface-document_folder"></a>

**`document_folder`** · `src/lib/workbench/__init__.py:46-48` · function · ×1 files · ×3 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

<a id="interface-kind_directory"></a>

**`kind_directory`** · `src/lib/workbench/__init__.py:41-43` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of every *kind* document, where their chats run unless they have a project folder of their own.

<a id="interface-new_folder"></a>

**`new_folder`** · `src/lib/workbench/__init__.py:52-61` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with everything inside, a folder that existed before never is.

<a id="interface-suffix_of"></a>

**`suffix_of`** · `src/lib/workbench/__init__.py:36-38` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

<a id="interface-directory_moves"></a>

**`directory_moves`** · `src/lib/workbench/__init__.py:70-72` · function · ×0 files · ×0 uses

```python
def directory_moves(root: Path, old: str, new: str) -> list[tuple[str, str]]
```

`(old, new)` absolute directory paths of every kind when project *old* becomes *new*, existing on disk or not.

<a id="interface-log"></a>

**`log`** · `src/lib/workbench/__init__.py:28` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project_directories"></a>

**`move_project_directories`** · `src/lib/workbench/__init__.py:88-107` · function · ×0 files · ×0 uses

```python
def move_project_directories(root: Path, old: str, new: str) -> list[tuple[Path, Path]]
```

Move every directory of project *old* to *new*, returning the moves done.

- A destination holding only empty directories (left by a deleted project) is removed first
- Any other existing destination raises FileExistsError
- A failed move puts back the ones already done, then raises

<a id="interface-project_directories"></a>

**`project_directories`** · `src/lib/workbench/__init__.py:64-67` · function · ×0 files · ×0 uses

```python
def project_directories(root: Path, slug: str) -> list[Path]
```

The existing document directories of project *slug*, one per kind at most.

<a id="interface-restore_directories"></a>

**`restore_directories`** · `src/lib/workbench/__init__.py:110-116` · function · ×0 files · ×0 uses

```python
def restore_directories(moves: list[tuple[Path, Path]]) -> None
```

Undo *moves* from `move_project_directories`, latest first, logging a move that cannot be undone.
