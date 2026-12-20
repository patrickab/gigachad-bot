# `src/backend/routes/schemas.py`

Request and response models shared across routes.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/document_library.py`](../../lib/document_library.py.md)
- [`src/lib/file_walk.py`](../../lib/file_walk.py.md)

## Imported by

- [`src/backend/routes/documents.py`](documents.py.md)
- [`src/backend/routes/file_attach.py`](file_attach.py.md)
- [`src/backend/routes/file_git.py`](file_git.py.md)
- [`src/backend/routes/file_roots.py`](file_roots.py.md)
- [`src/backend/routes/fileviewer.py`](fileviewer.py.md)
- [`src/backend/routes/histories.py`](histories.py.md)
- [`src/backend/routes/projects.py`](projects.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatSnapshot`](#interface-ChatSnapshot) | class | ×2 | ×2 | A chat as the client saves it, whether into the history or into a project tab. | `src/backend/routes/schemas.py:12-18` |
| [`FileContent`](#interface-FileContent) | class | ×2 | ×9 |  | `src/backend/routes/schemas.py:44-46` |
| [`FileListResponse`](#interface-FileListResponse) | class | ×2 | ×12 |  | `src/backend/routes/schemas.py:40-41` |
| [`FileMeta`](#interface-FileMeta) | class | ×2 | ×14 | A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree. | `src/backend/routes/schemas.py:21-27` |
| [`RootFile`](#interface-RootFile) | class | ×2 | ×7 | A file under a file root, or a worktree checkout named by its branch. | `src/backend/routes/schemas.py:49-53` |
| [`file_meta`](#interface-file_meta) | function | ×2 | ×10 | The API description of *path*, with any `path`/`name`/`mime` field replaced by *override*. | `src/backend/routes/schemas.py:30-32` |
| [`folder_meta`](#interface-folder_meta) | function | ×2 | ×2 | The API description of the folder entry *path* shown as *name*, with the tree of its files. | `src/backend/routes/schemas.py:35-37` |

<a id="interface-ChatSnapshot"></a>

**`ChatSnapshot`** · `src/backend/routes/schemas.py:12-18` · class · ×2 files · ×2 uses

```python
class ChatSnapshot(BaseModel)
```

A chat as the client saves it, whether into the history or into a project tab.

<a id="interface-FileContent"></a>

**`FileContent`** · `src/backend/routes/schemas.py:44-46` · class · ×2 files · ×9 uses

```python
class FileContent(BaseModel)
```

<a id="interface-FileListResponse"></a>

**`FileListResponse`** · `src/backend/routes/schemas.py:40-41` · class · ×2 files · ×12 uses

```python
class FileListResponse(BaseModel)
```

<a id="interface-FileMeta"></a>

**`FileMeta`** · `src/backend/routes/schemas.py:21-27` · class · ×2 files · ×14 uses

```python
class FileMeta(BaseModel)
```

A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree.

<a id="interface-RootFile"></a>

**`RootFile`** · `src/backend/routes/schemas.py:49-53` · class · ×2 files · ×7 uses

```python
class RootFile(BaseModel)
```

A file under a file root, or a worktree checkout named by its branch.

<a id="interface-file_meta"></a>

**`file_meta`** · `src/backend/routes/schemas.py:30-32` · function · ×2 files · ×10 uses

```python
def file_meta(path: str | Path, **override: str) -> FileMeta
```

The API description of *path*, with any `path`/`name`/`mime` field replaced by *override*.

<a id="interface-folder_meta"></a>

**`folder_meta`** · `src/backend/routes/schemas.py:35-37` · function · ×2 files · ×2 uses

```python
def folder_meta(path: str | Path, name: str) -> FileMeta
```

The API description of the folder entry *path* shown as *name*, with the tree of its files.
